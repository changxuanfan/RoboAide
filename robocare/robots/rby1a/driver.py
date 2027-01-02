"""The RB-Y1 controller: executes commands with the manufacturer's semantics (the dicts assembled by the builders in native.py) and
provides the common interface shared by the four robots.

Call step() once per simulation step; it only writes actuator ctrl (position targets, feed-forward torques, wheel speeds, gripper
targets) and does not change state variables.
It does not override the physics: wheel speeds, joint velocities and accelerations are planned within the limits of the official URDF
(which is what the real controller does itself); on contact execution continues as usual and the output is limited by the actuator limits.
"""

import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from robocare import acceleration
from robocare.robots.validation import number, vector

from . import patch
from .native import FinishCode, Status, limits, pose

GROUP_SDK = dict(torso="torso", arm_right="right_arm", arm_left="left_arm", head="head", base="mobility")
LINK_ALIAS = dict(
    ee_right=("site", patch.SITES["ee_right"]),
    ee_left=("site", patch.SITES["ee_left"]),
    base=("body", "base"),
    link_torso_5=("body", "link_torso_5"),
)
CART_CHAIN = dict(ee_right=["arm_right"], ee_left=["arm_left"], link_torso_5=["torso"])
POS_TOL, ROT_TOL = 0.003, 0.02  # Cartesian arrival tolerance
SETTLE_TIMEOUT = 2.0  # longest extra wait after the trajectory has finished
FALLEN_DEG = 30.0  # a base tilt above this counts as fallen
KI_RATIO = (
    3.0  # integral gain = 3 × kp (1/s): integral time constant about 0.33 s, much slower than the position loop itself
)
# default of default.se2_velocity_command.acceleration_limit on the SDK parameter page (angular rad/s², linear m/s²); the URDF
# wheel acceleration 3.1416 rad/s² conflicts with it and is only recorded
SE2_ACC = (1.0, 5.0)


COMMAND_FIELDS = {
    "joint_position": {"position", "velocity_limit", "acceleration_limit"},
    "cartesian": {"targets", "stop_position_error", "stop_orientation_error"},
    "impedance": {"ref", "link", "T", "k_trans", "k_rot", "zeta"},
    "gravity_compensation": {"on"},
    "se2_velocity": {"linear", "angular", "acc_limit"},
}


def _minjerk(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5, (30 * s**2 - 60 * s**3 + 30 * s**4)


def _minjerk_time(dist, vmax, amax):
    """Shortest time for a quintic (minimum-jerk) move over dist: peak velocity 1.875·d/T, peak acceleration 5.774·d/T²."""
    dist = np.abs(np.asarray(dist, float))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        tv = np.where(vmax > 0, 1.875 * dist / vmax, np.inf)
        ta = np.where(amax > 0, np.sqrt(5.7735 * dist / amax), np.inf)
    T = float(np.max(np.maximum(tv, ta))) if dist.size else 0.0
    if not np.isfinite(T):
        raise ValueError("the supplied limits require a non-finite trajectory duration")
    return T


def result(status, reason="", **applied):
    return dict(status=status, reason=reason, applied=applied)


def _ramp(position, target, step):
    """Limit one motor increment with the same finite, positive rate as the vector command."""
    delta = target - position
    return position + float(-step if delta < -step else step if delta > step else delta)


def _base_reached(command, target):
    """Two scalar float64 comparisons with the SE2 command's np.allclose tolerances."""
    for i in (0, 1):
        x, y = float(command[i]), float(target[i])
        if x != y and not (math.isfinite(y) and abs(x - y) <= 1e-9 + 1e-5 * abs(y)):
            return False
    return True


class Driver:
    """The common interface plus submit() with the manufacturer's semantics."""

    def __init__(self, model, data, prefix=""):
        self.model, self.data, self.prefix = model, data, prefix
        m, P = model, prefix
        self.base_body = m.body(P + "base").id
        self.free_q = int(m.jnt_qposadr[m.joint(P + "world_j").id])
        self.free_v = int(m.jnt_dofadr[m.joint(P + "world_j").id])
        self.groups = {g: list(names) for g, names in patch.GROUPS.items()}
        self.jid = {n: m.joint(P + n).id for g in self.groups.values() for n in g}
        self.group_of = {n: g for g, names in self.groups.items() for n in names}
        self.qadr = {n: int(m.jnt_qposadr[j]) for n, j in self.jid.items()}
        self.vadr = {n: int(m.jnt_dofadr[j]) for n, j in self.jid.items()}
        self.apos = {n: m.actuator(P + n + "_pos").id for n in self.jid}
        self.aff = {n: m.actuator(P + n + "_ff").id for n in self.jid}
        self.gains = {
            n: (float(m.actuator_gainprm[a, 0]), float(-m.actuator_biasprm[a, 2])) for n, a in self.apos.items()
        }
        self.wheel_act = [m.actuator(P + "left_wheel_act").id, m.actuator(P + "right_wheel_act").id]
        self.wheel_v = [
            int(m.jnt_dofadr[m.joint(P + "left_wheel").id]),
            int(m.jnt_dofadr[m.joint(P + "right_wheel").id]),
        ]
        self.finger_act = {s: m.actuator(P + f"{s}_finger_act").id for s in ("right", "left")}
        self.finger_q = {s: int(m.jnt_qposadr[m.joint(P + f"gripper_finger_{s[0]}1").id]) for s in ("right", "left")}
        self.finger_v = {s: int(m.jnt_dofadr[m.joint(P + f"gripper_finger_{s[0]}1").id]) for s in ("right", "left")}
        self.site = {k: m.site(P + v).id for k, v in patch.SITES.items()}
        self.sensor = {}
        for s in ("right", "left"):
            for kind in ("force", "torque"):
                sid = m.sensor(P + f"ft_{s}_{kind}").id
                self.sensor[(s, kind)] = (int(m.sensor_adr[sid]), int(m.sensor_dim[sid]))
        self.dt = m.opt.timestep
        self.limits = {n: patch.JOINTS[n] for n in self.jid}
        self.ft_bias = {s: np.zeros(6) for s in ("right", "left")}
        # the current task of each group (None = hold)
        self.task = {g: None for g in list(self.groups) + ["base", "hand_right", "hand_left"]}
        self.hold = {n: None for n in self.jid}  # joint position targets (hold)
        self.mode = {g: "position" for g in self.groups}
        self.base_cmd = np.zeros(2)  # the (v, w) being executed
        self.grip = {
            s: dict(target=-patch.FINGER_STROKE, ref=None, force=patch.GRIP_FORCE[1]) for s in ("right", "left")
        }
        self.time = 0.0
        self._scratch = mujoco.MjData(model)
        self.estopped = False
        self.base_acc = SE2_ACC
        self._init_hold()

    # ------------------------------------------------------------------ initialisation / placement
    def _init_hold(self):
        d = self.data
        self.integ = {n: 0.0 for n in self.jid}
        for n in self.jid:
            self.hold[n] = float(d.qpos[self.qadr[n]])
        for s in ("right", "left"):
            self.grip[s]["ref"] = float(d.qpos[self.finger_q[s]])
            self.grip[s]["target"] = self.grip[s]["ref"]
        self._write_hold()

    def set_pose(self, pose, base=None, gripper_open=True):
        """Sets a posture directly (only at the start): pose = {joint name: angle}; base = (x, y, heading in radians). Velocities are
        zeroed and all targets set to the current values."""
        d = self.data
        for n, q in pose.items():
            d.qpos[self.qadr[n]] = q
        if base is not None:
            x, y, yaw = base
            d.qpos[self.free_q : self.free_q + 3] = [x, y, d.qpos[self.free_q + 2]]
            d.qpos[self.free_q + 3 : self.free_q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        for s in ("right", "left"):
            if gripper_open:
                d.qpos[self.finger_q[s]] = -patch.FINGER_STROKE
                d.qpos[self.finger_q[s] + 1] = -patch.FINGER_STROKE
        d.qvel[:] = 0
        mujoco.mj_forward(self.model, d)
        self._init_hold()
        self.base_cmd[:] = 0

    # ------------------------------------------------------------------ common interface
    def capabilities(self):
        spec, grip = patch.specs()
        return dict(
            name=spec["name"],
            interface=spec["interface"],
            mass_kg=spec["mass_kg"],
            size_mm=spec["size_mm"],
            base=spec["base"],
            torso=spec["torso"],
            arm=spec["arm"],
            head=spec["head"],
            sensors=spec["sensors"],
            safety=spec["safety"],
            gripper=dict(
                grip,
                force_note="Force is half the motor effort and includes free motion. Contact peaks may exceed the limit. "
                "Zero force disables finger drive until a positive gripper force is set.",
            ),
            camera=dict(patch.CAMERA),
            groups={g: list(v) for g, v in self.groups.items()},
            hands=["hand_right", "hand_left"],
            holonomic=False,
            lateral_velocity="ignored (A-type differential-drive base; the lateral component of the manufacturer's SE2 command is ignored)",
            native=[
                "JointPositionCommand",
                "CartesianCommand",
                "ImpedanceControlCommand",
                "GravityCompensationCommand",
                "SE2VelocityCommand",
                "control_hold_time",
                "minimum_time",
                "FinishCode",
            ],
        )

    def state(self):
        m, d = self.model, self.data
        q = d.qpos[self.free_q + 3 : self.free_q + 7]
        yaw = float(Rotation.from_quat(q, scalar_first=True).as_euler("ZYX")[0])
        R = d.xmat[self.base_body].reshape(3, 3)
        v_world = d.qvel[
            self.free_v : self.free_v + 3
        ].copy()  # the free joint's linear velocity is in world coordinates
        w_local = d.qvel[self.free_v + 3 : self.free_v + 6].copy()  # angular velocity is in body coordinates
        joints = {}
        for n in self.jid:
            joints[n] = dict(
                q=float(d.qpos[self.qadr[n]]), dq=float(d.qvel[self.vadr[n]]), tau=float(d.qfrc_actuator[self.vadr[n]])
            )
        for k, w in zip(("left_wheel", "right_wheel"), self.wheel_v):
            joints[k] = dict(
                q=float(d.qpos[m.jnt_qposadr[m.joint(self.prefix + k).id]]),
                dq=float(d.qvel[w]),
                tau=float(d.qfrc_actuator[w]),
            )
        grippers, ee = {}, {}
        for s in ("right", "left"):
            qf = self.finger_q[s]
            # The soft coupling permits unequal finger travel under load.
            gap = max(0.0, -float(d.qpos[qf] + d.qpos[qf + 1]))
            grippers[s] = dict(
                opening_m=round(gap, 5),
                force_n=round(abs(float(d.actuator_force[self.finger_act[s]])) / 2, 3),
                target_m=round(-2 * self.grip[s]["target"], 5),
                force_limit_n=self.grip[s]["force"],
                ft_force=self.ft(s)[:3].round(3).tolist(),
                ft_torque=self.ft(s)[3:].round(4).tolist(),
            )
            sid = self.site[f"ee_{s}"]
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, d.site_xmat[sid])
            ee[s] = dict(pos=d.site_xpos[sid].round(5).tolist(), quat=quat.round(5).tolist())
        return dict(
            time=float(d.time),
            base=dict(
                pos=d.qpos[self.free_q : self.free_q + 3].round(5).tolist(),
                yaw=yaw,
                quat=q.round(6).tolist(),
                vel=v_world.round(4).tolist(),
                ang_vel=(R @ w_local).round(4).tolist(),
                vx=float((R.T @ v_world)[0]),
                wz=float((R @ w_local)[2]),
                command=self.base_cmd.round(4).tolist(),
            ),
            joints=joints,
            grippers=grippers,
            ee=ee,
            busy=self.busy(),
        )

    # ------------------------------------------------------------------ input checks and state rejections of the common interface
    def tilt_deg(self):
        return float(np.degrees(np.arccos(np.clip(self.data.xmat[self.base_body][8], -1.0, 1.0))))

    def rejected_reason(self):
        """Why the robot cannot execute commands in its current state (fallen, emergency stop); an empty string if it can. Every RB-Y1
        command can be preempted by a new one; there is no uninterruptible action."""
        if self.estopped:
            return "emergency stop pressed: motors powered off, joint brakes on; reset with estop(False) first"
        t = self.tilt_deg()
        if t > FALLEN_DEG:
            return f"robot tipped over (base tilt {t:.0f}° > {FALLEN_DEG:.0f}°)"
        return ""

    def estop(self, on=True):
        """Emergency stop (real robot: on power-off the joint brakes hold the posture, spec sheet safety). Pressed: cancels all
        commands, wheel speeds to zero, joints hold their current angles."""
        self.estopped = bool(on)
        if on:
            self.cancel(None)
            self.base_cmd[:] = 0.0
            for n in self.jid:
                self.hold[n] = float(self.data.qpos[self.qadr[n]])
            for s in ("right", "left"):
                self.grip[s]["target"] = self.grip[s]["ref"] = float(self.data.qpos[self.finger_q[s]])
        return result("accepted", "emergency stop" if on else "emergency stop reset", estop=bool(on))

    def base_velocity(self, vx=None, vy=None, wz=None, duration=None):
        vx, vy, wz, duration = (number(n, v) for n, v in (("vx", vx), ("vy", vy), ("wz", wz), ("duration", duration)))
        if duration < 0:
            raise ValueError(f"duration must not be negative ({duration})")
        why = self.rejected_reason()
        if why:
            return result("rejected", why, vx=vx, vy=vy, wz=wz, duration=duration)
        if not duration and any((vx, vy, wz)):
            out = self.base_velocity(0.0, 0.0, 0.0, 0.0)
            out.update(status="clipped", reason="zero duration requests a stop")
            return out
        rc = dict(
            base=dict(
                kind="se2_velocity",
                header=dict(control_hold_time=float(duration)),
                minimum_time=0.0,
                linear=np.array([vx, vy], float),
                angular=float(wz),
            )
        )
        info = self.submit(rc, None)
        return info["base"]

    def joints(self, group=None, positions=None, duration=None):
        if group in ("hand_right", "hand_left"):
            return result(
                "unsupported",
                "the RB-Y1 hand is a single-DoF parallel gripper with no finger joint group; use gripper(side, opening_m, force_n)",
                group=group,
            )
        if group not in self.groups:
            raise ValueError(
                f"no such group: {group!r}; this robot has {sorted(self.groups)} and hand_right / hand_left"
            )
        q = vector(f"{group} positions", positions, len(self.groups[group]))
        duration = number("duration", duration)
        if duration < 0:
            raise ValueError(f"duration must not be negative ({duration})")
        why = self.rejected_reason()
        if why:
            return result("rejected", why, group=group)
        rc = {
            group: dict(
                kind="joint_position", header=dict(control_hold_time=0.0), minimum_time=float(duration), position=q
            )
        }
        return self.submit(rc, None)[group]

    def gripper(self, side=None, opening_m=None, force_n=None):
        side = {"hand_right": "right", "hand_left": "left"}.get(side, side)
        if side not in ("right", "left"):
            raise ValueError(f"no such hand: {side!r} (right / left / hand_right / hand_left)")
        o, f = number("opening_m", opening_m), number("force_n", force_n)
        why = self.rejected_reason()
        if why:
            return result("rejected", why, side=side)
        reasons = []
        omax = 2 * patch.FINGER_STROKE
        oc = float(np.clip(o, 0.0, omax))
        if oc != o:
            reasons.append(f"opening {o:.4f} m outside [0, {omax:.3f}]")
        fc = float(np.clip(f, patch.GRIP_FORCE[0], patch.GRIP_FORCE[1]))
        if fc != f:
            reasons.append(f"grip force {f:.1f} N outside [{patch.GRIP_FORCE[0]}, {patch.GRIP_FORCE[1]}] N")
        g = self.grip[side]
        # A blocked or unpowered hand can be far from the old reference. Start
        # each ramp at the measured driven finger, including on force changes.
        g["ref"] = float(np.clip(self.data.qpos[self.finger_q[side]], -patch.FINGER_STROKE, 0.0))
        g["target"], g["force"] = (-oc / 2 if fc else g["ref"]), fc
        a = self.finger_act[side]
        self.model.actuator_forcerange[a] = [-2 * fc, 2 * fc]
        previous = self.task["hand_" + side]
        if previous and not previous["done"]:
            self._finish(previous, FinishCode.Preempted, "preempted by a new command")
        self.task["hand_" + side] = dict(
            kind="gripper", group="hand_" + side, t0=self.data.time, done=not fc, owner=None
        )
        if not fc:
            reasons.append("zero force disables finger drive")
        return result(
            "clipped" if o != oc or f != fc else "accepted", "; ".join(reasons), side=side, opening_m=oc, force_n=fc
        )

    def hold_gripper(self, side):
        task = self.task["hand_" + side]
        if task is not None and not task["done"]:
            self._finish(task, FinishCode.Canceled, "stopped")
        g = self.grip[side]
        g["ref"] = g["target"] = float(self.data.qpos[self.finger_q[side]])

    def busy(self):
        if np.any(np.abs(self.base_cmd) > 1e-9):  # the base is still decelerating
            return True
        return any(t and not t["done"] for t in self.task.values())

    # ------------------------------------------------------------------ wrist force/torque sensors
    def ft(self, side, raw=False):
        """Wrist six-axis force/torque (sensor frame, force N, torque N·m). By default the zero recorded by tare() is subtracted (the
        real sensor needs zeroing too: the gripper's own weight)."""
        if side not in ("left", "right") or not isinstance(raw, bool):
            raise ValueError("ft requires a side (left or right) and a boolean raw flag")
        out = np.zeros(6)
        for k, kind in enumerate(("force", "torque")):
            adr, dim = self.sensor[(side, kind)]
            out[3 * k : 3 * k + 3] = self.data.sensordata[adr : adr + dim]
        return out if raw else out - self.ft_bias[side]

    def tare(self, side=None):
        if side is not None and side not in ("left", "right"):
            raise ValueError("tare takes left or right, or omit side to zero both")
        for s in (side,) if side else ("right", "left"):
            self.ft_bias[s] = self.ft(s, raw=True)

    # ------------------------------------------------------------------ manufacturer semantics
    def submit(self, rc, feedback):
        """rc: {group: command dict}, group is torso / arm_right / arm_left / head / base. Returns {group: result in the common
        interface format}."""
        out = {}
        token = object()
        parts = []
        why = self.rejected_reason()
        if why:
            if feedback is not None:
                feedback.status, feedback.finish_code, feedback.reason = (
                    Status.Finished,
                    FinishCode.ControlManagerIdle if self.estopped else FinishCode.UnexpectedState,
                    why,
                )
                feedback._parts = []
                return token
            return {g: result("rejected", why) for g in rc}
        for group, cmd in rc.items():
            group = {"right_arm": "arm_right", "left_arm": "arm_left", "mobility": "base"}.get(group, group)
            if group not in self.task or group.startswith("hand_"):
                out[group] = result("unsupported", f"no such group: {group}")
                continue
            try:
                task, res = self._plan(group, cmd)
            except (ValueError, TypeError, KeyError, IndexError, OverflowError) as e:
                out[group] = result("unsupported", str(e))
                continue
            prev = self.task.get(group)
            if prev is not None and not prev.get("done"):
                self._finish(prev, FinishCode.Preempted, "preempted by a new command")
            if task["kind"] == "impedance" or (task["kind"] == "gravity_compensation" and task["on"]):
                self._zero_gains(group)
            elif group != "base":
                self._restore_gains(group)
            task.update(token=token, feedback=feedback, group=group, t0=self.data.time, done=False, owner=None)
            self.task[group] = task
            parts.append(task)
            out[group] = res
        if feedback is not None:
            feedback.status = Status.Running if parts else Status.Finished
            if not parts:
                feedback.finish_code = FinishCode.InitializationFailed
                feedback.reason = "; ".join(f"{g}: {r['reason']}" for g, r in out.items())
            feedback._parts = parts
        return out if feedback is None else token

    def cancel(self, token):
        for group, task in self.task.items():
            if task and not task["done"] and (token is None or task.get("token") is token):
                self.stop_group(group)

    def stop_group(self, group):
        """Cancel just this controller and latch its measured position."""
        if group.startswith("hand_"):
            self.hold_gripper(group[5:])
            return
        task = self.task[group]
        if task and not task["done"]:
            self._finish(task, FinishCode.Canceled, "cancelled")
        if group != "base":
            self._hold_measured(group)
        elif task:
            task["acc_limit"] = SE2_ACC

    def _hold_measured(self, group):
        for n in self.groups[group]:
            self.hold[n] = float(self.data.qpos[self.qadr[n]])
            self.integ[n] = 0.0

    def _finish(self, task, code, reason=""):
        task["done"], task["code"], task["reason"] = True, code, reason
        if task.get("group") == "base":
            task["stopping"] = True
        elif code == FinishCode.UnexpectedState and task.get("group") in self.groups:
            self._hold_measured(task["group"])
        fb = task.get("feedback")
        if fb is not None:
            fb.parts[task["group"]] = (code.value, reason)
            if all(t.get("done") for t in fb._parts):
                codes = [t["code"] for t in fb._parts]
                fb.finish_code = next((c for c in codes if c != FinishCode.Ok), FinishCode.Ok)
                fb.reason = "; ".join(f"{t['group']}: {t['reason']}" for t in fb._parts if t["reason"])
                fb.status = Status.Finished
        if task.get("kind") in ("impedance", "gravity_compensation"):
            self._restore_gains(task["group"])

    # ------------------------------------------------------------------ planning
    def _plan(self, group, cmd):
        if not isinstance(cmd, dict) or not isinstance(cmd.get("header", {}), dict):
            raise ValueError("command and header must be objects")
        kind = cmd.get("kind")
        if not isinstance(kind, str) or kind not in COMMAND_FIELDS:
            raise ValueError(f"unknown command: {kind}")
        header = cmd.get("header", {})
        extra = (set(cmd) - {"kind", "header", "minimum_time"} - COMMAND_FIELDS[kind]) | (
            set(header) - {"control_hold_time"}
        )
        if extra:
            raise ValueError(f"unknown fields for {kind}: {sorted(extra)}")
        hold = number("control_hold_time", header.get("control_hold_time", 0.0))
        tmin = number("minimum_time", cmd.get("minimum_time", 0.0))
        if hold < 0 or tmin < 0:
            raise ValueError("minimum_time and control_hold_time must be non-negative")
        if tmin and kind in ("impedance", "gravity_compensation"):
            raise ValueError("this mode applies immediately, use control_hold_time for its duration")
        if group == "base":
            if kind != "se2_velocity":
                raise ValueError(f"the base accepts only SE2VelocityCommand, got {kind}")
            return self._plan_se2(cmd, hold, tmin)
        if kind == "joint_position":
            return self._plan_joint(group, cmd, hold, tmin)
        if kind == "cartesian":
            return self._plan_cartesian(group, cmd, hold, tmin)
        if kind == "impedance":
            return self._plan_impedance(group, cmd, hold)
        if kind == "gravity_compensation":
            return self._plan_gravcomp(group, cmd, hold)
        raise ValueError(f"unknown command: {kind}")

    def _plan_joint(self, group, cmd, hold, tmin):
        names = self.groups[group]
        q = vector("position", cmd["position"], len(names))
        lo = np.array([self.limits[n]["range"][0] for n in names])
        hi = np.array([self.limits[n]["range"][1] for n in names])
        qc = np.clip(q, lo, hi)
        vmax = np.array([self.limits[n]["velocity"] for n in names])
        amax = np.array([self.limits[n]["accel"] for n in names])
        if "velocity_limit" in cmd:
            vmax = np.minimum(vmax, limits("velocity_limit", cmd["velocity_limit"], len(names)))
        if "acceleration_limit" in cmd:
            amax = np.minimum(amax, limits("acceleration_limit", cmd["acceleration_limit"], len(names)))
        start = np.array([self.data.qpos[self.qadr[n]] if self.mode[group] == "free" else self.hold[n] for n in names])
        need = _minjerk_time(qc - start, vmax, amax)
        T = max(tmin, need)
        reasons = []
        if (qc != q).any():
            bad = [f"{n} {v:.3f}→{c:.3f}" for n, v, c in zip(names, q, qc) if v != c]
            reasons.append("outside the joint range, clipped to the limit: " + ", ".join(bad))
        if need > tmin + 1e-9:
            reasons.append(
                f"the URDF velocity and acceleration limits allow {need:.2f} s at the fastest; duration extended from {tmin:.2f} s to {T:.2f} s"
            )
        status = "clipped" if reasons else "accepted"
        task = dict(kind="joint_position", names=names, start=start, goal=qc, T=T, hold=hold)
        return task, result(
            status, "; ".join(reasons), group=group, positions=qc.round(5).tolist(), duration=round(T, 4)
        )

    def _plan_se2(self, cmd, hold, tmin):
        lin = vector("linear", cmd.get("linear", [0.0, 0.0]), 2)
        w = number("angular", cmd.get("angular", 0.0))
        reasons = []
        vx, vy = float(lin[0]), float(lin[1])
        if vy != 0.0:
            reasons.append(f"the A-type differential-drive base ignores lateral velocity (vy={vy:g} → 0)")
        vmax = float(patch.SPEC["base"]["max_speed_m_s"]["value"])
        vxc = float(np.clip(vx, -vmax, vmax))
        if vxc != vx:
            reasons.append(f"forward velocity {vx:g} exceeds {vmax} m/s")
        # wheel speed limit: |v ± w·L/2| ≤ ωmax·r; scaled down proportionally when exceeded (keeps the turning radius)
        half = patch.WHEEL_BASE / 2
        lim = patch.WHEEL_VMAX * patch.WHEEL_R
        peak = max(abs(vxc + w * half), abs(vxc - w * half))
        wc = w
        if peak > lim + 1e-12:
            s = lim / peak
            vxc, wc = vxc * s, w * s
            reasons.append(
                f"wheel speed exceeds {patch.WHEEL_VMAX:.3f} rad/s, (v, w) scaled down to ({vxc:.3f}, {wc:.3f})"
            )
        target = np.array([vxc, wc])
        status = "clipped" if reasons else "accepted"
        # Freeze the rates used for this trajectory's ramp, braking and deadline.
        task = dict(
            kind="se2_velocity",
            target=target,
            start=self.base_cmd.copy(),
            tmin=tmin,
            hold=hold,
            reached=None,
            stopping=False,
            acc_limit=self.base_acc,
        )
        if "acc_limit" in cmd:
            if not isinstance(cmd["acc_limit"], (tuple, list)) or len(cmd["acc_limit"]) != 2:
                raise ValueError("acc_limit must be [linear, angular]")
            lin, ang = cmd["acc_limit"]
            rates = number("angular acceleration", ang), float(limits("linear acceleration", lin, 2)[0])
            if min(rates) <= 0:
                raise ValueError("base acceleration limits must be positive finite numbers")
            task["acc_limit"] = rates
        # An immediate stop must still brake if a later command has
        # lowered the acceleration parameter to a very small value.
        if not target.any() and not tmin and not hold and "acc_limit" not in cmd:
            task["acc_limit"] = SE2_ACC
        return task, result(status, "; ".join(reasons), vx=round(vxc, 5), vy=0.0, wz=round(wc, 5), duration=hold)

    def planned_duration(self, task):
        """Include the controller's limits, post-arrival hold and base braking."""
        hold = task.get("hold", 0.0)
        if task["kind"] == "se2_velocity":
            angular, linear = task.get("acc_limit", self.base_acc)
            rates = np.array([linear, angular])
            delta = np.abs(task["target"] - task["start"])
            with np.errstate(over="ignore"):
                up = max(task["tmin"], float(np.max(delta / rates))) if np.any(delta) else 0.0
                down = float(np.max(np.abs(task["target"]) / rates))
            return up + hold + down
        if task["kind"] in ("joint_position", "cartesian"):
            return task["T"] + hold
        return hold

    def _plan_cartesian(self, group, cmd, hold, tmin):
        targets = cmd.get("targets")
        if not isinstance(targets, (list, tuple)) or len(targets) != 1 or not isinstance(targets[0], dict):
            raise ValueError("give one Cartesian target per group")
        t = targets[0]
        if t["link"] not in CART_CHAIN or group not in CART_CHAIN[t["link"]]:
            raise ValueError(
                f"{group} cannot drive {t['link']} (available: ee_right→arm_right, ee_left→arm_left, link_torso_5→torso)"
            )
        if t["ref"] != "base":
            raise ValueError("only base is supported as the reference link")
        if set(t) != {"ref", "link", "T", "v", "w", "a"}:
            raise ValueError("a Cartesian target requires ref, link, T, v, w and a")
        T1 = pose(t["T"])
        if any(number(k, t[k]) <= 0 for k in ("v", "w", "a")):
            raise ValueError("velocity and acceleration limits must be positive")
        for key in ("stop_position_error", "stop_orientation_error"):
            if key in cmd and number(key, cmd[key]) <= 0:
                raise ValueError(f"{key} must be positive")
        p0, R0 = self._link_pose(t["link"], relative=True)
        p1, R1 = T1[:3, 3], T1[:3, :3]
        dist = float(np.linalg.norm(p1 - p0))
        # Shortest rotation in the base frame. Plain arrays also survive a
        # checkpoint taken partway through a Cartesian trajectory.
        rv = Rotation.from_matrix(R1 @ R0.T).as_rotvec().copy()
        ang = float(np.linalg.norm(rv))
        need = max(
            _minjerk_time([dist], np.array([t["v"]]), np.array([t["a"]])),
            _minjerk_time([ang], np.array([t["w"]]), np.array([np.inf])),
        )
        T = max(tmin, need, self.dt)
        names = self.groups[group]
        task = dict(
            kind="cartesian",
            names=names,
            link=t["link"],
            p0=p0,
            p1=p1,
            R0=R0,
            R1=R1,
            rv=rv,
            T=T,
            hold=hold,
            qref=np.array(
                [self.data.qpos[self.qadr[n]] if self.mode[group] == "free" else self.hold[n] for n in names]
            ),
            stop_p=cmd.get("stop_position_error"),
            stop_r=cmd.get("stop_orientation_error"),
        )
        reason = (
            f"the linear / angular velocity and acceleration limits allow {need:.2f} s at the fastest; duration extended from {tmin:.2f} s to {T:.2f} s"
            if need > tmin + 1e-9
            else ""
        )
        return task, result(
            "clipped" if reason else "accepted", reason, group=group, link=t["link"], duration=round(T, 4)
        )

    def _plan_impedance(self, group, cmd, hold):
        link = cmd.get("link")
        if link not in CART_CHAIN or group not in CART_CHAIN[link]:
            raise ValueError(f"{group} cannot do impedance control of {link} (no such chain)")
        if cmd.get("ref", "base") != "base":
            raise ValueError("only base is supported as the reference link")
        T = cmd.get("T")
        if T is None:
            p, R = self._link_pose(link, relative=True)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, p
        k_t, k_r = vector("k_trans", cmd["k_trans"], 3), vector("k_rot", cmd["k_rot"], 3)
        zeta = number("zeta", cmd["zeta"])
        if (k_t < 0).any() or (k_r < 0).any() or zeta < 0:
            raise ValueError("stiffness and damping must be non-negative")
        T = pose(T)
        # Leave room for products of position errors, gains and inertias.
        if max(k_t.max(), k_r.max(), zeta) > np.finfo(float).max ** 0.25:
            raise ValueError("impedance parameters too large for finite control outputs")
        task = dict(kind="impedance", names=self.groups[group], link=link, T=T, k=np.r_[k_t, k_r], zeta=zeta, hold=hold)
        return task, result("accepted", "", group=group, link=link)

    def _plan_gravcomp(self, group, cmd, hold):
        if not isinstance(cmd.get("on", True), bool):
            raise ValueError("on must be true or false")
        task = dict(kind="gravity_compensation", names=self.groups[group], on=cmd.get("on", True), hold=hold)
        return task, result("accepted", "", group=group, on=bool(cmd.get("on", True)))

    def _zero_gains(self, group):
        m = self.model
        for n in self.groups[group]:
            a = self.apos[n]
            m.actuator_gainprm[a, 0] = 0.0
            m.actuator_biasprm[a, 1] = 0.0
            m.actuator_biasprm[a, 2] = (
                -0.05 * self.gains[n][1]
            )  # keep 5% of the damping (in relaxed mode the real robot also has motor and gearbox damping)
        self.mode[group] = "free"

    def _restore_gains(self, group):
        if self.mode.get(group) == "position":
            return
        m = self.model
        for n in self.groups[group]:
            a = self.apos[n]
            kp, kv = self.gains[n]
            m.actuator_gainprm[a, 0] = kp
            m.actuator_biasprm[a, 1] = -kp
            m.actuator_biasprm[a, 2] = -kv
            self.hold[n] = float(self.data.qpos[self.qadr[n]])
            self.integ[n] = 0.0
        self.mode[group] = "position"

    # ------------------------------------------------------------------ kinematics
    def _link_pose(self, link, relative=True, data=None):
        d = data if data is not None else self.data
        kind, name = LINK_ALIAS[link]
        if kind == "site":
            i = self.site[{"ee_right": "ee_right", "ee_left": "ee_left"}[link]]
            p, R = d.site_xpos[i].copy(), d.site_xmat[i].reshape(3, 3).copy()
        else:
            i = self.model.body(self.prefix + name).id
            p, R = d.xpos[i].copy(), d.xmat[i].reshape(3, 3).copy()
        if relative:
            Rb, pb = d.xmat[self.base_body].reshape(3, 3), d.xpos[self.base_body]
            return Rb.T @ (p - pb), Rb.T @ R
        return p, R

    def _jacobian(self, link, names, data=None):
        """The 6×n Jacobian of link relative to base (in base coordinates) with respect to the joints names."""
        d = data if data is not None else self.data
        m = self.model
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        kind, name = LINK_ALIAS[link]
        if kind == "site":
            mujoco.mj_jacSite(m, d, jp, jr, self.site[link])
        else:
            mujoco.mj_jacBody(m, d, jp, jr, m.body(self.prefix + name).id)
        Rb = d.xmat[self.base_body].reshape(3, 3)
        cols = [self.vadr[n] for n in names]
        return np.vstack([Rb.T @ jp[:, cols], Rb.T @ jr[:, cols]])

    def ik(self, link, T, names=None, q0=None, iters=200, tol=(1e-3, 1e-2)):
        """Inverse kinematics (damped least squares, within the joint ranges): computed on a copy of the data, the simulation is not
        touched. Returns (q, position error m, orientation error rad)."""
        if link not in CART_CHAIN:
            raise ValueError(f"unknown link {link!r}, expected one of {sorted(CART_CHAIN)}")
        T = pose(T)
        if names is None:
            names = self.groups[CART_CHAIN[link][0]]
        if (
            not isinstance(names, (list, tuple))
            or not names
            or any(not isinstance(n, str) or n not in self.jid for n in names)
            or len(names) != len(set(names))
        ):
            raise ValueError("names must contain distinct joint names")
        if isinstance(iters, bool) or not isinstance(iters, (int, np.integer)) or not 1 <= iters <= 10000:
            raise ValueError("iters must be an integer from 1 to 10000")
        tol = vector("tol", tol, 2)
        if np.any(tol <= 0):
            raise ValueError("tol must contain positive position and orientation tolerances")
        d = self._scratch
        indices = [self.qadr[n] for n in names]
        lo, hi = np.array([self.limits[n]["range"] for n in names]).T
        seed = self.data.qpos[indices] if q0 is None else vector("q0", q0, len(names))
        if q0 is not None and (np.any(seed < lo) or np.any(seed > hi)):
            raise ValueError("q0 must be within the joint ranges")
        d.qpos[:] = self.data.qpos
        d.qpos[indices] = np.clip(seed, lo, hi)
        p1, R1 = T[:3, 3], T[:3, :3]
        # Evaluate the final iterate too, so the residuals describe the returned q.
        for step in range(int(iters) + 1):
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            p, R = self._link_pose(link, relative=True, data=d)
            e = np.r_[p1 - p, Rotation.from_matrix(R1 @ R.T).as_rotvec()]
            ep, er = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
            if step == iters or (ep < tol[0] and er < tol[1]):
                break
            J = self._jacobian(link, names, data=d)
            lam = 0.05
            dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), e)
            d.qpos[indices] = np.clip(d.qpos[indices] + np.clip(dq, -0.3, 0.3), lo, hi)
        return d.qpos[indices], ep, er

    # ------------------------------------------------------------------ every step
    def step(self):
        d = self.data
        ff, qd_ref = {}, {}
        for group in self.groups:
            task = self.task[group]
            if task is None or task.get("done"):
                continue
            getattr(self, "_step_" + task["kind"])(task, ff, qd_ref)
        self._step_base()
        self._step_grippers()
        self._write_hold(ff, qd_ref)
        self.time = d.time

    def _write_hold(self, ff=None, qd_ref=None):
        d = self.data
        if ff is None:
            ff = {}
        if qd_ref is None:
            qd_ref = {}
        fast = acceleration.current()
        if fast is not None:
            fast.hold_joints(self, ff, qd_ref, KI_RATIO)
            return
        qfrc_bias, qpos, ctrl = d.qfrc_bias, d.qpos, d.ctrl
        for n in self.jid:
            group = self.group_of[n]
            # gravity + Coriolis compensation (computed by the controller from the model and output by the motors, like the real
            # robot's gravity compensation)
            bias = float(qfrc_bias[self.vadr[n]])
            e = self.limits[n]["effort"]
            # min(max(x, lo), hi) is np.clip on one number, bit for bit (NaN included), without numpy's per-call overhead
            if self.mode[group] == "position":
                # One actuator of the position loop outputs the whole torque: kp(q_ref - q) + kv(q̇_ref - q̇) + τ_ff, clipped only once (= the
                # motor torque limit). The velocity feed-forward and compensation torque are converted into an offset of the target position:
                # ctrl = q_ref + (kv·q̇_ref + τ_ff) / kp
                kp, kv = self.gains[n]
                # integral term (the real joints have a PID position loop, the SDK has get/set_position_pid_gain): removes the static error
                # under load; the integral is limited to half the rated torque
                err = self.hold[n] - float(qpos[self.qadr[n]])
                self.integ[n] = float(min(max(self.integ[n] + KI_RATIO * kp * err * self.dt, -0.5 * e), 0.5 * e))
                extra = bias + ff.get(n, 0.0) + kv * qd_ref.get(n, 0.0) + self.integ[n]
                ctrl[self.apos[n]] = self.hold[n] + extra / kp
                ctrl[self.aff[n]] = 0.0
            else:
                # relaxed mode (gravity compensation, impedance): the position loop keeps only a little damping, torque goes through the feed-forward actuator
                ctrl[self.apos[n]] = float(qpos[self.qadr[n]])
                ctrl[self.aff[n]] = float(min(max(bias + ff.get(n, 0.0), -e), e))

    def _hold_done(self, task, t_reached):
        if task.get("reached") is None:
            task["reached"] = t_reached
        if self.data.time - task["reached"] >= task["hold"] - 1e-9:
            self._finish(task, FinishCode.Ok, task.get("note", ""))

    def _step_joint_position(self, task, ff, qd_ref):
        t = self.data.time - task["t0"]
        s = min(1.0, t / task["T"]) if task["T"] > 0 else 1.0
        pos, vel = _minjerk(s)
        dq = task["goal"] - task["start"]
        for k, n in enumerate(task["names"]):
            self.hold[n] = float(task["start"][k] + dq[k] * pos)
            qd_ref[n] = float(dq[k] * vel / task["T"]) if task["T"] > 0 and s < 1 else 0.0
        if s >= 1.0:
            err = max(abs(self.data.qpos[self.qadr[n]] - task["goal"][k]) for k, n in enumerate(task["names"]))
            if task.get("reached") is None and err > 0.02 and t < task["T"] + SETTLE_TIMEOUT:
                return  # still catching up (never catches up when blocked or saturated)
            if err > 0.02:
                task["note"] = (
                    f"trajectory finished; after {SETTLE_TIMEOUT} s the largest joint error is {err:.3f} rad (blocked or at the output limit)"
                )
                task["reached"] = task.get("reached") or self.data.time
                self._finish(task, FinishCode.UnexpectedState, task["note"])
                return
            self._hold_done(task, self.data.time)

    def _step_cartesian(self, task, ff, qd_ref):
        t = self.data.time - task["t0"]
        s = min(1.0, t / task["T"])
        pos, vel = _minjerk(s)
        pos = min(max(pos, 0.0), 1.0)
        p_des = task["p0"] + (task["p1"] - task["p0"]) * pos
        rv = task["rv"]
        R_des = Rotation.from_rotvec(rv * pos).as_matrix() @ task["R0"]
        v_des = (task["p1"] - task["p0"]) * vel / task["T"] if s < 1 else np.zeros(3)
        w_des = rv * vel / task["T"] if s < 1 else np.zeros(3)
        names = task["names"]
        if task["stop_p"] is not None or task["stop_r"] is not None:
            pa, Ra = self._link_pose(task["link"], relative=True)
            ep = np.linalg.norm(p_des - pa)
            er = Rotation.from_matrix(R_des @ Ra.T).magnitude()
            if (task["stop_p"] is not None and ep > task["stop_p"]) or (
                task["stop_r"] is not None and er > task["stop_r"]
            ):
                self._finish(
                    task,
                    FinishCode.UnexpectedState,
                    f"Cartesian tracking limit exceeded (position {ep:.5g} m, orientation {er:.5g} rad)",
                )
                return
        # solve with the reference trajectory's own joint angles (not the measured ones); the measured deviation is left to the position loop
        d = self._scratch
        d.qpos[:] = self.data.qpos
        for n, v in zip(names, task["qref"]):
            d.qpos[self.qadr[n]] = v
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        p, R = self._link_pose(task["link"], relative=True, data=d)
        e = np.r_[p_des - p, Rotation.from_matrix(R_des @ R.T).as_rotvec()]
        J = self._jacobian(task["link"], names, data=d)
        xdot = np.r_[v_des, w_des] + 20.0 * e
        qdot = J.T @ np.linalg.solve(J @ J.T + 0.03**2 * np.eye(6), xdot)
        vmax = np.array([self.limits[n]["velocity"] for n in names])
        scale = max(1.0, float(np.max(np.abs(qdot) / vmax)))
        qdot = qdot / scale
        lo = np.array([self.limits[n]["range"][0] for n in names])
        hi = np.array([self.limits[n]["range"][1] for n in names])
        task["qref"] = np.clip(task["qref"] + qdot * self.dt, lo, hi)
        for k, n in enumerate(names):
            self.hold[n] = float(task["qref"][k])
            qd_ref[n] = float(qdot[k])
        if s >= 1.0:
            pa, Ra = self._link_pose(task["link"], relative=True)
            ep = float(np.linalg.norm(task["p1"] - pa))
            er = float(np.linalg.norm(Rotation.from_matrix(task["R1"] @ Ra.T).as_rotvec()))
            if ep < POS_TOL and er < ROT_TOL:
                self._hold_done(task, self.data.time)
            elif t > task["T"] + SETTLE_TIMEOUT:
                self._finish(
                    task,
                    FinishCode.UnexpectedState,
                    f"out of reach or blocked: remaining position error {ep * 1000:.1f} mm, orientation error {np.degrees(er):.1f}°",
                )

    def _step_impedance(self, task, ff, qd_ref):
        names = task["names"]
        p, R = self._link_pose(task["link"], relative=True)
        T = task["T"]
        e = np.r_[T[:3, 3] - p, Rotation.from_matrix(T[:3, :3] @ R.T).as_rotvec()]
        J = self._jacobian(task["link"], names)
        qd = np.array([self.data.qvel[self.vadr[n]] for n in names])
        xd = J @ qd
        # damping = 2ζ√(K·Λ), Λ the diagonal of the task-space inertia (at the current posture)
        M = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, self.data, M)
        cols = [self.vadr[n] for n in names]
        Mi = np.linalg.inv(M[np.ix_(cols, cols)])
        lam = 1.0 / np.maximum(np.diag(J @ Mi @ J.T), 1e-6)
        D = 2 * task["zeta"] * np.sqrt(task["k"] * lam)
        tau = J.T @ (task["k"] * e - D * xd)
        for k, n in enumerate(names):
            ff[n] = ff.get(n, 0.0) + float(tau[k])
        if task["hold"] > 0 and self.data.time - task["t0"] >= task["hold"]:
            self._finish(task, FinishCode.Ok)

    def _step_gravity_compensation(self, task, ff, qd_ref):
        if (not task["on"] or task["hold"] > 0) and self.data.time - task["t0"] >= task["hold"]:
            self._finish(task, FinishCode.Ok)

    def _step_base(self):
        """SE2 velocity ramp, as the SDK's SE2VelocityCommand: the acceleration limit is a parameter the caller can set
        (set_acceleration_limit in the command, or set_base_acceleration()), by default the SDK parameter page's
        default.se2_velocity_command.acceleration_limit = [angular 1.0 rad/s², x 5.0 m/s²]; minimum_time sets the shortest ramp time.
        The URDF wheel acceleration 3.1416 rad/s² (0.314 m/s²) conflicts with it and is only recorded, not enforced. What is physically
        reached depends on the wheel motor torque and wheel-floor friction."""
        task = self.task["base"]
        d = self.data
        half = patch.WHEEL_BASE / 2
        if task is None or task.get("stopping") or task.get("done"):
            target = (0.0, 0.0)
        else:
            target = task["target"]
        acc = self.base_acc if task is None or "acc_limit" not in task else task["acc_limit"]
        rate_w, rate_v = acc
        if task is not None and not task.get("done") and task["tmin"] > 0:
            dv, dw = np.abs(task["target"] - task["start"])
            rate_v = min(rate_v, dv / task["tmin"]) if dv > 0 else rate_v
            rate_w = min(rate_w, dw / task["tmin"]) if dw > 0 else rate_w
        cur = self.base_cmd
        new = cur.copy()
        new[0] = _ramp(cur[0], target[0], rate_v * self.dt)
        new[1] = _ramp(cur[1], target[1], rate_w * self.dt)
        self.base_cmd = new
        wl, wr = new[0] - new[1] * half, new[0] + new[1] * half
        d.ctrl[self.wheel_act[0]] = wl / patch.WHEEL_R
        d.ctrl[self.wheel_act[1]] = wr / patch.WHEEL_R
        if task is not None and not task.get("done"):
            if _base_reached(self.base_cmd, task["target"]):
                self._hold_done(task, d.time)

    def set_base_acceleration(self, linear=None, angular=None):
        """Default acceleration limit for subsequent SE2VelocityCommands. A running command retains its original rates.
        Default [linear 5.0 m/s², angular 1.0 rad/s²] (SDK defaults). Not clipped to the physical capability: beyond what the wheel
        motors can deliver it still executes, and the actual acceleration depends on motor torque and friction."""
        lin, ang = number("linear", linear), number("angular", angular)
        if lin <= 0 or ang <= 0:
            raise ValueError("the acceleration limit must be positive")
        self.base_acc = (ang, lin)
        return result("accepted", "", linear=lin, angular=ang)

    def _step_grippers(self):
        d = self.data
        for s in ("right", "left"):
            g = self.grip[s]
            step = patch.FINGER_SPEED * self.dt
            g["ref"] = _ramp(g["ref"], g["target"], step)
            d.ctrl[self.finger_act[s]] = g["ref"]
            task = self.task["hand_" + s]
            if task is not None and not task.get("done"):
                q, v = float(d.qpos[self.finger_q[s]]), float(d.qvel[self.finger_v[s]])
                arrived = (
                    abs(g["ref"] - g["target"]) < 1e-9
                    and (abs(q - g["target"]) < 0.001 or abs(v) < 1e-3)
                    and d.time - task["t0"] > 0.05
                )
                if arrived:
                    task["done"] = True
                    task["code"] = FinishCode.Ok
