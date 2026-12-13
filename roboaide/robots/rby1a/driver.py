"""The RB-Y1 controller: executes commands with the manufacturer's semantics (the dicts assembled by the builders in native.py) and
provides the common interface shared by the four robots.

Call step() once per simulation step; it only writes actuator ctrl (position targets, feed-forward torques, wheel speeds, gripper
targets) and does not change state variables.
It does not override the physics: wheel speeds, joint velocities and accelerations are planned within the limits of the official URDF
(which is what the real controller does itself); on contact execution continues as usual and the output is limited by the actuator limits.
"""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from . import patch
from .native import FinishCode, Status

GROUP_SDK = dict(torso="torso", arm_right="right_arm", arm_left="left_arm", head="head", base="mobility")
LINK_ALIAS = dict(ee_right=("site", patch.SITES["ee_right"]), ee_left=("site", patch.SITES["ee_left"]),
                  base=("body", "base"), link_torso_5=("body", "link_torso_5"))
CART_CHAIN = dict(ee_right=["arm_right"], ee_left=["arm_left"], link_torso_5=["torso"])
POS_TOL, ROT_TOL = 0.003, 0.02          # Cartesian arrival tolerance
SETTLE_TIMEOUT = 2.0                    # longest extra wait after the trajectory has finished
FALLEN_DEG = 30.0                       # a base tilt above this counts as fallen
KI_RATIO = 3.0                          # integral gain = 3 × kp (1/s): integral time constant about 0.33 s, much slower than the position loop itself
# default of default.se2_velocity_command.acceleration_limit on the SDK parameter page (angular rad/s², linear m/s²); the URDF
# wheel acceleration 3.1416 rad/s² conflicts with it and is only recorded
SE2_ACC = (1.0, 5.0)


def _minjerk(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4)


def _minjerk_time(dist, vmax, amax):
    """Shortest time for a quintic (minimum-jerk) move over dist: peak velocity 1.875·d/T, peak acceleration 5.774·d/T²."""
    dist = np.abs(np.asarray(dist, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        tv = np.where(vmax > 0, 1.875 * dist / vmax, np.inf)
        ta = np.where(amax > 0, np.sqrt(5.7735 * dist / amax), np.inf)
    return float(np.max(np.maximum(tv, ta))) if dist.size else 0.0


def result(status, reason="", **applied):
    return dict(status=status, reason=reason, applied=applied)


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
        self.gains = {n: (float(m.actuator_gainprm[a, 0]), float(-m.actuator_biasprm[a, 2])) for n, a in self.apos.items()}
        self.wheel_act = [m.actuator(P + "left_wheel_act").id, m.actuator(P + "right_wheel_act").id]
        self.wheel_v = [int(m.jnt_dofadr[m.joint(P + "left_wheel").id]), int(m.jnt_dofadr[m.joint(P + "right_wheel").id])]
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
        self.hold = {n: None for n in self.jid}                   # joint position targets (hold)
        self.mode = {g: "position" for g in self.groups}
        self.base_cmd = np.zeros(2)                               # the (v, w) being executed
        self.grip = {s: dict(target=-patch.FINGER_STROKE, ref=None, force=patch.GRIP_FORCE[1]) for s in ("right", "left")}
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
            d.qpos[self.free_q:self.free_q + 3] = [x, y, d.qpos[self.free_q + 2]]
            d.qpos[self.free_q + 3:self.free_q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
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
        return dict(name=spec["name"], interface=spec["interface"], mass_kg=spec["mass_kg"], size_mm=spec["size_mm"],
                    base=spec["base"], torso=spec["torso"], arm=spec["arm"], head=spec["head"], sensors=spec["sensors"], safety=spec["safety"],
                    gripper=grip, camera=dict(patch.CAMERA),
                    groups={g: list(v) for g, v in self.groups.items()}, hands=["hand_right", "hand_left"],
                    holonomic=False, lateral_velocity="ignored (A-type differential-drive base; the lateral component of the manufacturer's SE2 command is ignored)",
                    native=["JointPositionCommand", "CartesianCommand", "ImpedanceControlCommand", "GravityCompensationCommand",
                            "SE2VelocityCommand", "control_hold_time", "minimum_time", "FinishCode"])

    def state(self):
        m, d = self.model, self.data
        q = d.qpos[self.free_q + 3:self.free_q + 7]
        yaw = float(Rotation.from_quat(q, scalar_first=True).as_euler("ZYX")[0])
        R = d.xmat[self.base_body].reshape(3, 3)
        v_world = d.qvel[self.free_v:self.free_v + 3].copy()             # the free joint's linear velocity is in world coordinates
        w_local = d.qvel[self.free_v + 3:self.free_v + 6].copy()         # angular velocity is in body coordinates
        joints = {}
        for n in self.jid:
            joints[n] = dict(q=float(d.qpos[self.qadr[n]]), dq=float(d.qvel[self.vadr[n]]), tau=float(d.qfrc_actuator[self.vadr[n]]))
        for k, w in zip(("left_wheel", "right_wheel"), self.wheel_v):
            joints[k] = dict(q=float(d.qpos[m.jnt_qposadr[m.joint(self.prefix + k).id]]), dq=float(d.qvel[w]), tau=float(d.qfrc_actuator[w]))
        grippers, ee = {}, {}
        for s in ("right", "left"):
            qf = float(d.qpos[self.finger_q[s]])
            grippers[s] = dict(opening_m=round(-2 * qf, 5), force_n=round(abs(float(d.actuator_force[self.finger_act[s]])) / 2, 3),
                               target_m=round(-2 * self.grip[s]["target"], 5), force_limit_n=self.grip[s]["force"],
                               ft_force=self.ft(s)[:3].round(3).tolist(), ft_torque=self.ft(s)[3:].round(4).tolist())
            sid = self.site[f"ee_{s}"]
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, d.site_xmat[sid])
            ee[s] = dict(pos=d.site_xpos[sid].round(5).tolist(), quat=quat.round(5).tolist())
        return dict(time=float(d.time),
                    base=dict(pos=d.qpos[self.free_q:self.free_q + 3].round(5).tolist(), yaw=yaw, quat=q.round(6).tolist(),
                              vel=v_world.round(4).tolist(), ang_vel=(R @ w_local).round(4).tolist(),
                              vx=float((R.T @ v_world)[0]), wz=float((R @ w_local)[2]), command=self.base_cmd.round(4).tolist()),
                    joints=joints, grippers=grippers, ee=ee, busy=self.busy())

    # ------------------------------------------------------------------ input checks and state rejections of the common interface
    @staticmethod
    def _num(name, v):
        """Malformed input (not a number, NaN, infinity) always raises ValueError."""
        if isinstance(v, bool) or v is None:
            raise ValueError(f"{name} must be a number, got {v!r}")
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number, got {v!r}") from None
        if not np.isfinite(x):
            raise ValueError(f"{name} must not be NaN or infinity")
        return x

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
        vx, vy, wz, duration = (self._num(n, v) for n, v in (("vx", vx), ("vy", vy), ("wz", wz), ("duration", duration)))
        if duration < 0:
            raise ValueError(f"duration must not be negative ({duration})")
        why = self.rejected_reason()
        if why:
            return result("rejected", why, vx=vx, vy=vy, wz=wz, duration=duration)
        rc = dict(base=dict(kind="se2_velocity", header=dict(control_hold_time=float(duration)), minimum_time=0.0,
                            linear=np.array([vx, vy], float), angular=float(wz)))
        info = self.submit(rc, None)
        return info["base"]

    def joints(self, group=None, positions=None, duration=None):
        if group in ("hand_right", "hand_left"):
            return result("unsupported", "the RB-Y1 hand is a single-DoF parallel gripper with no finger joint group; use gripper(side, opening_m, force_n)", group=group)
        if group not in self.groups:
            raise ValueError(f"no such group: {group!r}; this robot has {sorted(self.groups)} and hand_right / hand_left")
        if positions is None or isinstance(positions, (str, bytes)):
            raise ValueError("positions must be a list of numbers")
        try:
            vals = list(positions)
        except TypeError:
            raise ValueError("positions must be a list of numbers") from None
        q = np.array([self._num(f"positions[{i}]", v) for i, v in enumerate(vals)])
        if len(q) != len(self.groups[group]):
            raise ValueError(f"{group} has {len(self.groups[group])} joints, got {len(q)} values")
        duration = self._num("duration", duration)
        if duration < 0:
            raise ValueError(f"duration must not be negative ({duration})")
        why = self.rejected_reason()
        if why:
            return result("rejected", why, group=group)
        rc = {group: dict(kind="joint_position", header=dict(control_hold_time=0.0), minimum_time=float(duration), position=q)}
        return self.submit(rc, None)[group]

    def gripper(self, side=None, opening_m=None, force_n=None):
        side = {"hand_right": "right", "hand_left": "left"}.get(side, side)
        if side not in ("right", "left"):
            raise ValueError(f"no such hand: {side!r} (right / left / hand_right / hand_left)")
        o, f = self._num("opening_m", opening_m), self._num("force_n", force_n)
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
        g["target"], g["force"] = -oc / 2, fc
        a = self.finger_act[side]
        self.model.actuator_forcerange[a] = [-2 * fc, 2 * fc]
        self.task["hand_" + side] = dict(kind="gripper", t0=self.data.time, done=False)
        return result("clipped" if reasons else "accepted", "; ".join(reasons), side=side, opening_m=oc, force_n=fc)

    def busy(self):
        if np.any(np.abs(self.base_cmd) > 1e-9):            # the base is still decelerating
            return True
        return any(t is not None and not t.get("done", False) and t.get("kind") not in ("impedance", "gravity_compensation") or
                   (t is not None and not t.get("done", False) and t.get("hold", 0) > 0) for t in self.task.values())

    # ------------------------------------------------------------------ wrist force/torque sensors
    def ft(self, side, raw=False):
        """Wrist six-axis force/torque (sensor frame, force N, torque N·m). By default the zero recorded by tare() is subtracted (the
        real sensor needs zeroing too: the gripper's own weight)."""
        out = np.zeros(6)
        for k, kind in enumerate(("force", "torque")):
            adr, dim = self.sensor[(side, kind)]
            out[3 * k:3 * k + 3] = self.data.sensordata[adr:adr + dim]
        return out if raw else out - self.ft_bias[side]

    def tare(self, side=None):
        for s in ((side,) if side else ("right", "left")):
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
                feedback.status, feedback.finish_code, feedback.reason = Status.Finished, FinishCode.ControlManagerIdle if self.estopped else FinishCode.UnexpectedState, why
                feedback._parts = []
                return token
            return {g: result("rejected", why) for g in rc}
        for group, cmd in rc.items():
            group = {"right_arm": "arm_right", "left_arm": "arm_left", "mobility": "base"}.get(group, group)
            if group not in self.task or group.startswith("hand_"):
                out[group] = result("unsupported", f"no such group: {group}")
                continue
            prev = self.task.get(group)
            if prev is not None and not prev.get("done"):
                self._finish(prev, FinishCode.Preempted, "preempted by a new command")
            try:
                task, res = self._plan(group, cmd)
            except ValueError as e:
                out[group] = result("unsupported", str(e))
                continue
            task.update(token=token, feedback=feedback, group=group, t0=self.data.time, done=False)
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
        for t in self.task.values():
            if t is not None and not t.get("done") and (token is None or t.get("token") is token):
                self._finish(t, FinishCode.Canceled, "cancelled")

    def _finish(self, task, code, reason=""):
        task["done"], task["code"], task["reason"] = True, code, reason
        if task.get("group") == "base":
            task["stopping"] = True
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
        kind = cmd.get("kind")
        hold = float(cmd.get("header", {}).get("control_hold_time", 0.0))
        tmin = float(cmd.get("minimum_time", 0.0))
        if not np.isfinite([hold, tmin]).all() or hold < 0 or tmin < 0:
            raise ValueError("minimum_time and control_hold_time must be non-negative finite numbers")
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
        q = np.asarray(cmd["position"], float)
        if len(q) != len(names):
            raise ValueError(f"{group} has {len(names)} joints, got {len(q)} values")
        if not np.isfinite(q).all():
            raise ValueError("the positions contain non-finite numbers")
        lo = np.array([self.limits[n]["range"][0] for n in names])
        hi = np.array([self.limits[n]["range"][1] for n in names])
        qc = np.clip(q, lo, hi)
        vmax = np.array([self.limits[n]["velocity"] for n in names])
        amax = np.array([self.limits[n]["accel"] for n in names])
        if "velocity_limit" in cmd:
            vmax = np.minimum(vmax, np.abs(cmd["velocity_limit"]))
        if "acceleration_limit" in cmd:
            amax = np.minimum(amax, np.abs(cmd["acceleration_limit"]))
        start = np.array([self.hold[n] for n in names])
        need = _minjerk_time(qc - start, vmax, amax)
        T = max(tmin, need)
        reasons = []
        if (qc != q).any():
            bad = [f"{n} {v:.3f}→{c:.3f}" for n, v, c in zip(names, q, qc) if v != c]
            reasons.append("outside the joint range, clipped to the limit: " + ", ".join(bad))
        if need > tmin + 1e-9:
            reasons.append(f"the URDF velocity and acceleration limits allow {need:.2f} s at the fastest; duration extended from {tmin:.2f} s to {T:.2f} s")
        self._restore_gains(group)
        status = "clipped" if (qc != q).any() else "accepted"
        task = dict(kind="joint_position", names=names, start=start, goal=qc, T=T, hold=hold)
        return task, result(status, "; ".join(reasons), group=group, positions=qc.round(5).tolist(), duration=round(T, 4))

    def _plan_se2(self, cmd, hold, tmin):
        lin = np.asarray(cmd.get("linear", [0, 0]), float)
        w = float(cmd.get("angular", 0.0))
        if lin.size != 2 or not np.isfinite(lin).all() or not np.isfinite(w):
            raise ValueError("SE2 velocity needs [vx, vy] and wz, three finite numbers")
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
            reasons.append(f"wheel speed exceeds {patch.WHEEL_VMAX:.3f} rad/s, (v, w) scaled down to ({vxc:.3f}, {wc:.3f})")
        target = np.array([vxc, wc])
        status = "clipped" if reasons else "accepted"
        task = dict(kind="se2_velocity", target=target, start=self.base_cmd.copy(), tmin=tmin, hold=hold, reached=None, stopping=False)
        if "acc_limit" in cmd:
            lin, ang = cmd["acc_limit"]
            task["acc_limit"] = (abs(float(ang)), abs(float(np.ravel(lin)[0])))
        return task, result(status, "; ".join(reasons), vx=round(vxc, 5), vy=0.0, wz=round(wc, 5), duration=hold)

    def _plan_cartesian(self, group, cmd, hold, tmin):
        targets = cmd.get("targets") or []
        if len(targets) != 1:
            raise ValueError("give one Cartesian target per group")
        t = targets[0]
        if t["link"] not in CART_CHAIN or group not in CART_CHAIN[t["link"]]:
            raise ValueError(f"{group} cannot drive {t['link']} (available: ee_right→arm_right, ee_left→arm_left, link_torso_5→torso)")
        if t["ref"] != "base":
            raise ValueError("only base is supported as the reference link")
        if not np.isfinite(t["T"]).all() or min(t["v"], t["w"], t["a"]) <= 0:
            raise ValueError("the target pose must be finite and the velocity and acceleration limits positive")
        p0, R0 = self._link_pose(t["link"], relative=True)
        p1, R1 = t["T"][:3, 3], t["T"][:3, :3]
        dist = float(np.linalg.norm(p1 - p0))
        ang = float(np.linalg.norm(Rotation.from_matrix(R1 @ R0.T).as_rotvec()))
        need = max(_minjerk_time([dist], np.array([t["v"]]), np.array([t["a"]])), _minjerk_time([ang], np.array([t["w"]]), np.array([np.inf])))
        T = max(tmin, need, self.dt)
        names = self.groups[group]
        self._restore_gains(group)
        task = dict(kind="cartesian", names=names, link=t["link"], p0=p0, p1=p1, slerp=Slerp([0, 1], Rotation.from_matrix([R0, R1])),
                    T=T, hold=hold, qref=np.array([self.hold[n] for n in names]),
                    stop_p=cmd.get("stop_position_error"), stop_r=cmd.get("stop_orientation_error"))
        reason = f"the linear / angular velocity and acceleration limits allow {need:.2f} s at the fastest; duration extended from {tmin:.2f} s to {T:.2f} s" if need > tmin + 1e-9 else ""
        return task, result("accepted", reason, group=group, link=t["link"], duration=round(T, 4))

    def _plan_impedance(self, group, cmd, hold):
        link = cmd.get("link")
        if link not in CART_CHAIN or group not in CART_CHAIN[link]:
            raise ValueError(f"{group} cannot do impedance control of {link} (no such chain)")
        T = cmd.get("T")
        if T is None:
            p, R = self._link_pose(link, relative=True)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, p
        k_t, k_r = np.asarray(cmd["k_trans"], float), np.asarray(cmd["k_rot"], float)
        if (k_t < 0).any() or (k_r < 0).any() or not np.isfinite(np.r_[k_t, k_r]).all():
            raise ValueError("stiffness must be non-negative finite numbers")
        self._zero_gains(group)
        task = dict(kind="impedance", names=self.groups[group], link=link, T=np.asarray(T, float), k=np.r_[k_t, k_r], zeta=float(cmd["zeta"]), hold=hold)
        return task, result("accepted", "", group=group, link=link)

    def _plan_gravcomp(self, group, cmd, hold):
        if cmd.get("on", True):
            self._zero_gains(group)
        else:
            self._restore_gains(group)
        task = dict(kind="gravity_compensation", names=self.groups[group], on=cmd.get("on", True), hold=hold)
        return task, result("accepted", "", group=group, on=bool(cmd.get("on", True)))

    def _zero_gains(self, group):
        m = self.model
        for n in self.groups[group]:
            a = self.apos[n]
            m.actuator_gainprm[a, 0] = 0.0
            m.actuator_biasprm[a, 1] = 0.0
            m.actuator_biasprm[a, 2] = -0.05 * self.gains[n][1]          # keep 5% of the damping (in relaxed mode the real robot also has motor and gearbox damping)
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
        group = CART_CHAIN[link][0]
        names = names or self.groups[group]
        d = self._scratch
        d.qpos[:] = self.data.qpos
        if q0 is not None:
            for n, v in zip(names, q0):
                d.qpos[self.qadr[n]] = v
        lo = np.array([self.limits[n]["range"][0] for n in names])
        hi = np.array([self.limits[n]["range"][1] for n in names])
        p1, R1 = T[:3, 3], T[:3, :3]
        ep = er = np.inf
        for _ in range(iters):
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            p, R = self._link_pose(link, relative=True, data=d)
            e = np.r_[p1 - p, Rotation.from_matrix(R1 @ R.T).as_rotvec()]
            ep, er = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
            if ep < tol[0] and er < tol[1]:
                break
            J = self._jacobian(link, names, data=d)
            lam = 0.05
            dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
            q = np.array([d.qpos[self.qadr[n]] for n in names]) + np.clip(dq, -0.3, 0.3)
            q = np.clip(q, lo, hi)
            for n, v in zip(names, q):
                d.qpos[self.qadr[n]] = v
        return np.array([d.qpos[self.qadr[n]] for n in names]), ep, er

    # ------------------------------------------------------------------ every step
    def step(self):
        d = self.data
        ff = {n: 0.0 for n in self.jid}
        qd_ref = {n: 0.0 for n in self.jid}
        for group in self.groups:
            task = self.task[group]
            if task is None or (task.get("done") and task["kind"] not in ("impedance", "gravity_compensation")):
                continue
            if task.get("done") and task["kind"] in ("impedance", "gravity_compensation"):
                continue
            getattr(self, "_step_" + task["kind"])(task, ff, qd_ref)
        self._step_base()
        self._step_grippers()
        self._write_hold(ff, qd_ref)
        self.time = d.time

    def _write_hold(self, ff=None, qd_ref=None):
        d = self.data
        ff, qd_ref = ff or {}, qd_ref or {}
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
                return                                   # still catching up (never catches up when blocked or saturated)
            if err > 0.02:
                task["note"] = f"trajectory finished; after {SETTLE_TIMEOUT} s the largest joint error is {err:.3f} rad (blocked or at the output limit)"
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
        R_des = task["slerp"]([pos]).as_matrix()[0]
        v_des = (task["p1"] - task["p0"]) * vel / task["T"] if s < 1 else np.zeros(3)
        rv = (task["slerp"]([1.0]) * task["slerp"]([0.0]).inv()).as_rotvec()[0]
        w_des = rv * vel / task["T"] if s < 1 else np.zeros(3)
        names = task["names"]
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
        qdot = J.T @ np.linalg.solve(J @ J.T + 0.03 ** 2 * np.eye(6), xdot)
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
            er = float(np.linalg.norm(Rotation.from_matrix(task["slerp"]([1.0]).as_matrix()[0] @ Ra.T).as_rotvec()))
            if ep < POS_TOL and er < ROT_TOL:
                self._hold_done(task, self.data.time)
            elif t > task["T"] + SETTLE_TIMEOUT:
                self._finish(task, FinishCode.UnexpectedState, f"out of reach or blocked: remaining position error {ep * 1000:.1f} mm, orientation error {np.degrees(er):.1f}°")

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
            ff[n] += float(tau[k])
        if task["hold"] > 0 and self.data.time - task["t0"] >= task["hold"]:
            self._finish(task, FinishCode.Ok)

    def _step_gravity_compensation(self, task, ff, qd_ref):
        if task["hold"] > 0 and self.data.time - task["t0"] >= task["hold"]:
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
            target = np.zeros(2)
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
        new[0] = cur[0] + float(np.clip(target[0] - cur[0], -rate_v * self.dt, rate_v * self.dt))
        new[1] = cur[1] + float(np.clip(target[1] - cur[1], -rate_w * self.dt, rate_w * self.dt))
        self.base_cmd = new
        wl, wr = new[0] - new[1] * half, new[0] + new[1] * half
        d.ctrl[self.wheel_act[0]] = wl / patch.WHEEL_R
        d.ctrl[self.wheel_act[1]] = wr / patch.WHEEL_R
        if task is not None and not task.get("done"):
            if np.allclose(self.base_cmd, task["target"], atol=1e-9):
                self._hold_done(task, d.time)

    def set_base_acceleration(self, linear=None, angular=None):
        """Acceleration limit of the base ramp (chosen by the caller; the acceleration limit semantics of the SDK's SE2VelocityCommand).
        Default [linear 5.0 m/s², angular 1.0 rad/s²] (SDK defaults). Not clipped to the physical capability: beyond what the wheel
        motors can deliver it still executes, and the actual acceleration depends on motor torque and friction."""
        lin, ang = self._num("linear", linear), self._num("angular", angular)
        if lin <= 0 or ang <= 0:
            raise ValueError("the acceleration limit must be positive")
        self.base_acc = (ang, lin)
        return result("accepted", "", linear=lin, angular=ang)

    def _step_grippers(self):
        d = self.data
        for s in ("right", "left"):
            g = self.grip[s]
            step = patch.FINGER_SPEED * self.dt
            g["ref"] = g["ref"] + float(np.clip(g["target"] - g["ref"], -step, step))
            d.ctrl[self.finger_act[s]] = g["ref"]
            task = self.task["hand_" + s]
            if task is not None and not task.get("done"):
                q, v = float(d.qpos[self.finger_q[s]]), float(d.qvel[self.finger_v[s]])
                arrived = abs(g["ref"] - g["target"]) < 1e-9 and (abs(q - g["target"]) < 0.001 or abs(v) < 1e-3) and d.time - task["t0"] > 0.05
                if arrived:
                    task["done"] = True
                    task["code"] = FinishCode.Ok
